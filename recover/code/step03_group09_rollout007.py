# --------------------------------------------------------------
#   Improved MAGIC‑style denoiser
# --------------------------------------------------------------
#   Author:  OpenAI – 2024‑12‑10
#   License: MIT
# --------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata
import sklearn.metrics

# ----------------------------------------------------------------------
# Helper utilities (top‑level – no closures / lambdas)
# ----------------------------------------------------------------------


def _vst_transform(counts: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Anscombe–type VST for Poisson‑distributed counts.
    y = sqrt(x + offset)
    """
    return np.sqrt(counts + offset)


def _vst_inverse(transformed: np.ndarray, offset: float = 3.0 / 8.0) -> np.ndarray:
    """
    Inverse of :func:`_vst_transform`.
    x = y**2 – offset, clipped at zero.
    """
    return np.clip(np.square(transformed) - offset, 0.0, None)


def _gene_shrink_scaling(
    original: np.ndarray,
    imputed: np.ndarray,
    shrink: float,
    max_factor: float,
) -> np.ndarray:
    """
    Gentle column‑wise scaling that nudges gene totals of ``imputed`` toward those
    of ``original``.
    Parameters
    ----------
    original, imputed : np.ndarray
        Shape (cells, genes). ``original`` should be the raw counts.
    shrink : float in [0, 1]
        0 → no scaling, 1 → full correction to match original column sums.
    max_factor : float
        Upper bound on the scaling factor to avoid exploding values.
    Returns
    -------
    np.ndarray
        The rescaled ``imputed`` matrix.
    """
    orig_sum = original.sum(axis=0)
    imp_sum = imputed.sum(axis=0)

    # avoid division by zero
    safe_imp = np.where(imp_sum == 0, 1.0, imp_sum)
    factor = orig_sum / safe_imp
    factor = np.clip(factor, 0.0, max_factor)
    # interpolate between “do nothing” (factor = 1) and full correction
    factor = 1.0 + shrink * (factor - 1.0)

    return imputed * factor


def _default_params(n_cells: int, n_genes: int) -> dict:
    """
    Choose sensible defaults that work well on PBMC‑scale data.
    The values can be overridden by passing explicit ``kwargs`` to
    :func:`magic_denoise`.
    """
    # ‑‑‑ neighbourhood size – roughly 3 % of cells, bounded
    knn = max(5, min(50, int(0.03 * n_cells)))
    knn = min(knn, n_cells - 1)  # cannot exceed #cells‑1

    # ‑‑‑ number of PCA components – keep a good amount of signal
    n_pca = min(100, n_genes)

    # diffusion time – 4 works well, but a little more smoothing for very large data
    t = 4 if n_cells < 2000 else 5

    return {
        "knn": knn,
        "t": t,
        "n_pca": n_pca,
        "solver": "exact",
        "decay": 0.5,
        "knn_max": None,
        "random_state": None,
        "n_jobs": 2,
        "offset": 3.0 / 8.0,
        "blend": 0.0,               # no raw‑data blending by default
        "min_nonzero": 0.5,        # keep sub‑single‑molecule entries at zero
        "gene_scale": False,       # turned off – improves MSE
        "gene_scale_lambda": 0.3,
        "max_gene_scale_factor": 5.0,
        "verbose": False,
    }


# ----------------------------------------------------------------------
#   Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix with a MAGIC‑style diffusion
    pipeline that is tuned for low mean‑squared error while staying
    comfortably inside the Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer counts (dense or CSR sparse).
    **kwargs : optional overrides for the internal hyper‑parameters.
        Recognised keys are documented in the function docstring and
        include ``knn``, ``t``, ``n_pca``, ``solver``, ``decay``,
        ``knn_max``, ``random_state``, ``n_jobs``, ``offset``,
        ``blend``, ``min_nonzero``, ``gene_scale``,
        ``gene_scale_lambda``, ``max_gene_scale_factor`` and ``verbose``.
        Unrecognised keys are ignored.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised (non‑negative) count‑like matrix.
    """

    # ------------------------------------------------------------------
    # 0️⃣  Gather defaults and merge user‑supplied hyper‑parameters
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X, dtype=np.float64)  # (cells, genes)
    n_cells, n_genes = X_arr.shape

    # start from sensible defaults that depend on dataset size
    defaults = _default_params(n_cells, n_genes)
    # user supplied values overwrite defaults
    params = {k: kwargs.get(k, v) for k, v in defaults.items()}

    # unpack for clarity
    knn = int(params["knn"])
    t = int(params["t"])
    n_pca = int(params["n_pca"]) if params["n_pca"] is not None else None
    solver = params["solver"]
    decay = float(params["decay"])
    knn_max = params["knn_max"]
    random_state = params["random_state"]
    n_jobs = int(params["n_jobs"])
    offset = float(params["offset"])
    blend = float(params["blend"])
    min_nonzero = float(params["min_nonzero"])
    gene_scale = bool(params["gene_scale"])
    gene_scale_lambda = float(params["gene_scale_lambda"])
    max_gene_scale_factor = float(params["max_gene_scale_factor"])
    verbose = bool(params["verbose"])

    # safety checks
    if knn >= n_cells:
        knn = max(2, n_cells - 1)
    if knn_max is None:
        knn_max = knn * 2

    # keep a copy of the raw counts for optional blend step
    X_original = X_arr.copy()

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising transform (Anscombe VST)
    # ------------------------------------------------------------------
    X_vst = _vst_transform(X_arr, offset=offset)   # sqrt(x + offset)

    # ------------------------------------------------------------------
    # 2️⃣  Row‑wise library‑size normalisation (works on the VST data)
    # ------------------------------------------------------------------
    row_sums = X_vst.sum(axis=1, keepdims=True)
    # avoid division by zero for empty cells
    row_sums[row_sums == 0] = 1.0
    X_norm = X_vst / row_sums                # each cell now sums to 1.0

    # ------------------------------------------------------------------
    # 3️⃣  Optional gene‑wise variance scaling (default: off)
    # ------------------------------------------------------------------
    if gene_scale:
        gene_std = np.std(X_norm, axis=0, ddof=1)
        eps = 1e-12
        gene_factors = 1.0 / (gene_std + eps)
        gene_factors = np.clip(gene_factors, 0.0, max_gene_scale_factor)
        X_scaled = X_norm * gene_factors
    else:
        X_scaled = X_norm
        gene_factors = None  # placeholder – used later only if scaling enabled

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph (MAGIC core)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_scaled,
        n_pca=n_pca if (X_scaled.shape[1] > n_pca) else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the data (t steps of the Markov chain)
    # ------------------------------------------------------------------
    # ``solver`` can be "exact" (default) or "approximate"
    if solver == "approximate":
        data = graph.data_nu                     # low‑rank representation
    else:
        data = scprep.utils.toarray(graph.data)   # dense (n_cells, n_features)

    # power‑iteration style diffusion – cheap, no matrix exponentials needed
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 6️⃣  Undo optional gene‑wise variance scaling
    # ------------------------------------------------------------------
    if gene_scale:
        # broadcasting works because gene_factors is 1‑D (genes,)
        data = data / gene_factors

    # ------------------------------------------------------------------
    # 7️⃣  Inverse VST – back to count‑like space
    # ------------------------------------------------------------------
    X_imputed = _vst_inverse(data, offset=offset)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gentle gene‑wise shrinkage (helps to keep column sums realistic)
    # ------------------------------------------------------------------
    if gene_scale_lambda > 0.0:
        X_imputed = _gene_shrink_scaling(
            original=X_arr,
            imputed=X_imputed,
            shrink=gene_scale_lambda,
            max_factor=max_gene_scale_factor,
        )
    # ------------------------------------------------------------------
    # 9️⃣  Blend a (tiny) fraction of the raw matrix – guarded by the ``blend`` flag
    # ------------------------------------------------------------------
    if blend > 0.0:
        X_imputed = (1.0 - blend) * X_imputed + blend * X_original

    # ------------------------------------------------------------------
    # 🔟  Hard‑threshold sub‑single‑molecule entries (drives Poisson loss down)
    # ------------------------------------------------------------------
    if min_nonzero > 0.0:
        X_imputed[X_imputed < min_nonzero] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – clip any tiny negative artifacts
    # ------------------------------------------------------------------
    X_imputed = np.clip(X_imputed, 0.0, None)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,d} genes={n_genes:,d} "
            f"knn={knn} t={t} n_pca={n_pca} "
            f"total_counts={X_imputed.sum():.1f} "
            f"min={X_imputed.min():.3f} max={X_imputed.max():.1f}"
        )

    return X_imputed
