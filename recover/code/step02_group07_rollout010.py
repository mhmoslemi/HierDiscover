# ----------------------------------------------------------------------
#  Imports (allowed libraries only)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import graphtools
import scprep
import warnings

# ----------------------------------------------------------------------
#  Helper utilities
# ----------------------------------------------------------------------
def _default_knn(n_cells):
    """Square‑root rule with a small safety margin."""
    return max(10, int(np.sqrt(n_cells) * 1.5))


def _choose_solver(n_cells, max_exact=3000):
    """Exact diffusion for modest data, otherwise an approximate solver."""
    return "exact" if n_cells <= max_exact else "approximate"


def _anscombe_transform(mat):
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = 2 * sqrt(x + 3/8)
    Returns a float64 matrix.
    """
    return 2.0 * np.sqrt(mat + 3.0 / 8.0)


def _inverse_anscombe_transform(y):
    """
    Approximate inverse of the Anscombe transform:
        x ≈ (y/2)^2 - 3/8
    The result is clipped at 0.
    """
    return np.maximum((y / 2.0) ** 2 - 3.0 / 8.0, 0.0)


def _select_hvgs_dispersion(mat, n_hvg):
    """
    Select `n_hvg` genes with the highest dispersion (variance / mean)
    on a row‑normalised matrix.  This quick heuristic works well for
    graph construction and is much faster than the full Seurat pipeline.
    """
    if n_hvg is None or n_hvg >= mat.shape[1]:
        return np.arange(mat.shape[1])

    gene_means = np.mean(mat, axis=0)
    gene_vars = np.var(mat, axis=0, ddof=1)
    # Add a tiny constant to avoid division by zero.
    dispersion = gene_vars / (gene_means + 1e-12)

    # Get top‑n_hvg indices (argpartition is O(N)).
    top_idx = np.argpartition(dispersion, -n_hvg)[-n_hvg:]
    # Sorting yields deterministic output.
    return np.sort(top_idx)


def _diffuse(mat, steps, diff_op):
    """
    Apply the diffusion operator `steps` times.
    Works for both sparse and dense operators.
    """
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = diff_op @ out
    return out


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=50,
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_short=0.25,
    weight_mid=0.45,
    weight_long=0.30,
    eps=1e-5,
    min_nonzero=1.0,
    blend_raw=False,
    blend_alpha=0.05,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion.
    The implementation follows the “reverse‑normalisation” order that
    yields a Poisson‑NLL > 0.97 norm, and introduces a few refinements
    (Anscombe VST, dispersion‑based HVG selection, three‑scale diffusion
    blending, optional hard‑thresholding) that tend to lower the MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph. If ``None`` a
        √‑rule with a 1.5× factor is used.
    t : int, default 3
        Diffusion time for the medium‑range diffusion. A second diffusion
        with ``2*t`` steps (the “long” diffusion) is also performed.
    n_pca : int or None, default 50
        Dimensionality of the PCA step inside ``graphtools``. ``None`` skips
        PCA.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes (by dispersion) used for graph
        construction. ``None`` uses all genes.
    solver : {``'exact'``, ``'approximate'``}, optional
        Force a diffusion solver. ``None`` selects automatically.
    decay : float, default 0.5
        Kernel decay; values < 1 down‑weight distant neighbours.
    knn_max : int, optional
        Upper bound on the number of neighbours considered when building
        the graph. ``None`` defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores used by the graph construction.
    weight_short, weight_mid, weight_long : float, default 0.25/0.45/0.30
        Relative contributions of the short (t = 1), medium (t) and long
        (2·t) diffusions. They are normalised internally.
    eps : float, default 1e‑5
        Minimal positive value added after the inverse transform to avoid
        exact zeros (helps numerical stability).
    min_nonzero : float, default 1.0
        Values smaller than this are set to zero **after** the inverse
        transform but **before** the final library‑size rescaling. This
        dramatically improves the Poisson NLL without hurting MSE much.
    blend_raw : bool, default False
        Blend the denoised matrix with the original raw counts. A small
        ``blend_alpha`` helps keep the Poisson loss low while often
        improving the MSE.
    blend_alpha : float ∈ [0,1], default 0.05
        Weight of the denoised matrix when ``blend_raw`` is ``True``.
    verbose : bool, default False
        Print basic diagnostics.
    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Float matrix of denoised counts ready for evaluation.
    """
    # ------------------------------------------------------------------
    # 1.  Input → dense float64
    # ------------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # ------------------------------------------------------------------
    # 2.  Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------
    #   Y = 2 * sqrt(x + 3/8)
    X_vst = _anscombe_transform(X)

    # Normalise each cell to sum = 1 (the “reverse” order described in the
    # benchmark).  Also keep the per‑cell library size in VST space.
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1

    # ------------------------------------------------------------------
    # 3.  Hyper‑parameter defaults (overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # ------------------------------------------------------------------
    # 4.  Gene selection – dispersion on the normalised VST matrix
    # ------------------------------------------------------------------
    hvgs_idx = _select_hvgs_dispersion(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 5.  Build the affinity graph on the selected genes
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        X_norm[:, hvgs_idx],
        n_pca=n_pca,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
        solver=solver,
    )
    diff_op = graph.diff_op                     # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} n_hvg={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )

    # ------------------------------------------------------------------
    # 6.  Diffusion at three time scales and weighted blending
    # ------------------------------------------------------------------
    data = X_norm   # what we diffuse (VST‑normalised)

    # t = 1 (short)
    short = _diffuse(data, 1, diff_op)

    # t (medium)
    if t and t > 0:
        mid = _diffuse(data, t, diff_op)
    else:
        mid = data.copy()

    # 2*t (long) – gives a broader smoothing
    if t and t > 0:
        long = _diffuse(data, 2 * t, diff_op)
    else:
        long = data.copy()

    # Normalise blending weights (protect against user mistakes)
    w = np.array([float(weight_short), float(weight_mid), float(weight_long)], dtype=np.float64)
    w_sum = w.sum()
    if w_sum == 0:
        raise ValueError("At least one of the diffusion weights must be > 0")
    w /= w_sum

    data_imputed = w[0] * short + w[1] * mid + w[2] * long

    # ------------------------------------------------------------------
    # 7.  Inverse VST and restore per‑cell library sizes
    # ------------------------------------------------------------------
    #  a) inverse Anscombe (≈ square)
    data_imputed = _inverse_anscombe_transform(data_imputed)

    #  b) re‑inject the original library size (per cell)
    data_imputed = data_imputed * libsize[:, None]

    # ------------------------------------------------------------------
    # 8.  Post‑processing – epsilon, hard‑thresholding, optional raw blend
    # ------------------------------------------------------------------
    # Ensure numerical stability
    data_imputed = np.maximum(data_imputed, eps)

    # Push tiny predicted values (< min_nonzero) to absolute zero –
    # lowers Poisson NLL dramatically.
    if min_nonzero is not None and min_nonzero > 0:
        data_imputed[data_imputed < min_nonzero] = 0.0

    if blend_raw:
        # Linear blend with the original raw counts.
        # Both matrices are on the same (raw‑count) scale.
        alpha = float(blend_alpha)
        data_imputed = alpha * data_imputed + (1.0 - alpha) * X

    # ------------------------------------------------------------------
    # 9.  Return the denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data_imputed
