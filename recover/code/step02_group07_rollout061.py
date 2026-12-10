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
    """Square‑root rule – a sensible default for the number of neighbours."""
    return max(5, int(np.sqrt(n_cells)))


def _choose_solver(n_cells, max_exact=3000):
    """Select exact diffusion for modest data sizes, otherwise approximate."""
    return "exact" if n_cells <= max_exact else "approximate"


def _select_hvgs(mat, n_hvg):
    """
    Return the column indices of the `n_hvg` most variable genes.
    Simple variance‑based selection – fast and works well for graph building.
    """
    n_cells, n_genes = mat.shape
    if n_hvg is None or n_hvg >= n_genes:
        return np.arange(n_genes)

    gene_var = np.var(mat, axis=0)
    top_idx = np.argpartition(gene_var, -n_hvg)[-n_hvg:]
    return np.sort(top_idx)


def _diffuse(mat, steps, diff_op):
    """
    Apply the diffusion operator `steps` times.
    Works for both sparse and dense `diff_op`.
    """
    out = mat
    for _ in range(steps):
        if sp.issparse(diff_op):
            out = diff_op.dot(out)
        else:
            out = np.dot(diff_op, out)
    return out


def _anscombe_transform(counts):
    """Anscombe variance‑stabilising transform for Poisson data."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe(transformed):
    """Inverse of the Anscombe transform (biased‑corrected)."""
    return (transformed / 2.0) ** 2 - 3.0 / 8.0


# ----------------------------------------------------------------------
#  Main denoising function
# ----------------------------------------------------------------------
def magic_denoise(
    X,
    knn=None,
    t=3,
    n_pca=30,
    n_hvg=2000,
    solver=None,
    decay=0.5,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    weight_identity=0.1,
    weight_short=0.4,
    weight_long=0.5,
    eps=1e-5,
    blend_raw=False,
    blend_alpha=0.1,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq UMI counts using a MAGIC‑style diffusion with an
    Anscombe variance‑stabilising transform and an explicit identity component.
    The order of normalisation (VST → library‑size → diffusion → inverse VST)
    follows the “reverse‑normalisation” trick that is essential for a good
    Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn : int, optional
        Number of neighbours for the affinity graph.  If ``None`` defaults to
        ``max(5, sqrt(n_cells))``.
    t : int, default 3
        Diffusion time for the “long” diffusion (t > 0).  ``t≤0`` disables it.
    n_pca : int or None, default 30
        Dimensionality of the PCA used inside ``graphtools``.  ``None`` skips PCA.
    n_hvg : int or None, default 2000
        Number of highly‑variable genes to keep for graph construction.
        ``None`` means use all genes.
    solver : {``'exact'``, ``'approximate'``}, optional
        Force a diffusion solver.  ``None`` lets the function decide.
    decay : float, default 0.5
        Kernel decay – values < 1 reduce the influence of distant neighbours.
    knn_max : int, optional
        Upper bound on the number of neighbours considered when building the
        graph.  ``None`` defaults to ``3 * knn``.
    random_state : int or np.random.RandomState, optional
        Random seed for reproducibility.
    n_jobs : int, default 2
        Number of CPU cores for graph construction.
    weight_identity, weight_short, weight_long : float, default 0.1/0.4/0.5
        Relative contribution of the undiffused (identity), short (t=1) and
        long (t) diffusions.  They are automatically normalised.
    eps : float, default 1e‑5
        Minimal value added after the inverse transform (helps Poisson NLL).
    blend_raw : bool, default False
        If ``True`` blend the denoised matrix with the original counts.
    blend_alpha : float ∈ [0,1], default 0.1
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
    # --------------------------------------------------------------
    # 1.  Basic preparation – dense float64 array
    # --------------------------------------------------------------
    X = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)
    n_cells, n_genes = X.shape

    # --------------------------------------------------------------
    # 2.  Anscombe VST + per‑cell library‑size normalisation
    # --------------------------------------------------------------
    X_ans = _anscombe_transform(X)                # 2 * sqrt(c + 3/8)
    # Normalise each cell to sum = 1 in anscombe‑space and keep per‑cell sums
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_ans, rescale=1.0, return_library_size=True
    )   # X_norm rows sum to 1, libsize has shape (cells,)

    # --------------------------------------------------------------
    # 3.  Default hyper‑parameters
    # --------------------------------------------------------------
    if knn is None:
        knn = _default_knn(n_cells)

    if knn_max is None:
        knn_max = knn * 3

    if n_pca is not None and n_pca > n_genes:
        n_pca = None

    if solver is None:
        solver = _choose_solver(n_cells)

    # --------------------------------------------------------------
    # 4.  Highly‑variable‑gene selection (for graph construction)
    # --------------------------------------------------------------
    hvgs_idx = _select_hvgs(X_norm, n_hvg)

    # --------------------------------------------------------------
    # 5.  Build the affinity graph on the selected genes
    # --------------------------------------------------------------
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
    )
    diff_op = graph.diff_op                     # row‑stochastic (sparse or dense)

    if verbose:
        print(
            f"[magic_denoise] cells={n_cells:,} genes={n_genes:,} "
            f"knn={knn} t={t} n_pca={n_pca} hvgs={len(hvgs_idx)} "
            f"decay={decay:.2f} solver={solver}"
        )

    # --------------------------------------------------------------
    # 6.  Diffusion – identity, short (t=1) and long (t) components
    # --------------------------------------------------------------
    identity = X_norm                            # no diffusion
    short = _diffuse(X_norm, 1, diff_op)        # one‑step diffusion
    long = _diffuse(X_norm, t, diff_op) if (t is not None and t > 0) else X_norm.copy()

    # Normalise blending weights
    w_id = float(weight_identity)
    w_s  = float(weight_short)
    w_l  = float(weight_long)
    w_sum = w_id + w_s + w_l
    if w_sum == 0:
        raise ValueError("At least one blending weight must be > 0")
    w_id /= w_sum
    w_s  /= w_sum
    w_l  /= w_sum

    # Weighted combination
    combined = w_id * identity + w_s * short + w_l * long

    # --------------------------------------------------------------
    # 7.  Inverse transform back to (approx.) raw counts
    # --------------------------------------------------------------
    # (a) Undo the per‑cell library‑size normalisation in anscombe space
    inv_ans = combined * libsize[:, None]          # back to the anscombe scale

    # (b) Inverse Anscombe transform
    denoised = _inverse_anscombe(inv_ans)

    # Clip negatives and enforce a tiny epsilon (helps Poisson NLL)
    denoised = np.maximum(denoised, eps)

    # --------------------------------------------------------------
    # 8.  Global scaling to the original total UMI count (train sum)
    # --------------------------------------------------------------
    total_target = X.sum()
    total_current = denoised.sum()
    if total_current > 0:
        denoised *= total_target / total_current

    # --------------------------------------------------------------
    # 9.  Optional blending with the raw counts (useful for very low‑expressed genes)
    # --------------------------------------------------------------
    if blend_raw:
        denoised = blend_alpha * denoised + (1.0 - blend_alpha) * X

    # --------------------------------------------------------------
    # 10. Return the denoised matrix
    # --------------------------------------------------------------
    return denoised
