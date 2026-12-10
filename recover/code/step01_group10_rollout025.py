# -------------------------------------------------------------
# Helper functions – defined at the top level
# -------------------------------------------------------------
import numpy as np
import scipy.sparse
import scprep
import graphtools
from typing import Optional, Tuple, List


def _variance_stabilise_counts(
    X,
    use_anscombe: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a variance‑stabilising transform (square‑root or Anscombe) to raw
    counts, then row‑normalise to sum = 1.

    Returns the normalised matrix and the per‑cell library size *after*
    the transform (i.e. the sum of transformed counts before normalisation).
    """
    X = scprep.utils.toarray(X).astype(np.float64)

    if use_anscombe:
        # Anscombe transform: 2 * sqrt(x + 3/8)
        X_trans = 2.0 * np.sqrt(X + 3.0 / 8.0)
    else:
        X_trans = np.sqrt(X)

    # Normalise rows to sum = 1 and keep the “library size” before normalisation
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
    )
    return X_norm, libsize


def _inverse_variance_transform(
    X_normed: np.ndarray,
    libsize: np.ndarray,
    use_anscombe: bool = False,
) -> np.ndarray:
    """
    Inverse the variance‑stabilising transform and restore the original
    per‑cell library size.

    Parameters
    ----------
    X_normed : (n_cells, n_genes) float
        Row‑normalised data in the transformed space (sqrt/Anscombe) that
        may have been diffused.
    libsize : (n_cells,) float
        Library sizes that were returned by ``_variance_stabilise_counts``.
    use_anscombe : bool
        Whether the Anscombe transform was used originally.

    Returns
    -------
    denoised : (n_cells, n_genes) float
        Matrix on the raw‑count scale.
    """
    if use_anscombe:
        # Approximate unbiased inverse of the Anscombe transform
        # (x/2)^2 - 3/8
        X_inv = (X_normed / 2.0) ** 2 - 3.0 / 8.0
        X_inv = np.clip(X_inv, 0.0, None)
    else:
        # Simple inverse of sqrt
        X_inv = np.square(X_normed)

    # Restore original library size (row‑wise multiplication)
    denoised = X_inv * libsize[:, np.newaxis]
    return denoised


def _build_diffusion_graph(
    X_norm: np.ndarray,
    knn: int = 30,
    n_pca: int = 50,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 1,
) -> graphtools.Graph:
    """
    Construct a `graphtools.Graph` on a row‑normalised matrix.
    """
    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_norm,
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    return graph


def _get_low_dim_representation(
    graph: graphtools.Graph, solver: str = "approximate"
) -> np.ndarray:
    """
    Return the matrix on which diffusion will be performed.
    """
    if solver == "approximate":
        return graph.data_nu
    else:
        return scprep.utils.to_array_or_spmatrix(graph.data)


def _diffuse_representation(
    diff_op: scipy.sparse.spmatrix,
    rep: np.ndarray,
    t: int,
) -> np.ndarray:
    """
    Apply the diffusion operator `t` times by simple matrix multiplication.
    """
    if t <= 0:
        return rep.copy()
    out = rep.copy()
    for _ in range(t):
        out = diff_op.dot(out)
    return out


def _multi_diffuse(
    diff_op: scipy.sparse.spmatrix,
    rep: np.ndarray,
    t_vals: List[int],
) -> np.ndarray:
    """
    Diffuse the same representation for several diffusion times and
    return the *average* of the results.
    """
    if not t_vals:
        return rep.copy()
    diffused_sum = np.zeros_like(rep, dtype=np.float64)
    for ti in t_vals:
        diffused_sum += _diffuse_representation(diff_op, rep, ti)
    return diffused_sum / len(t_vals)


def _blend_original_and_diffused(
    original: np.ndarray,
    diffused: np.ndarray,
    blend: float,
) -> np.ndarray:
    """
    Convex blend of the original representation and the diffused one.
    """
    if blend >= 1.0:
        return diffused
    if blend <= 0.0:
        return original
    return blend * diffused + (1.0 - blend) * original


def _inverse_transform_back_to_gene_space(
    graph: graphtools.Graph,
    low_dim: np.ndarray,
    solver: str = "approximate",
) -> np.ndarray:
    """
    Map a low‑dimensional (or full‑dimensional) representation back to gene
    space.
    """
    if solver == "approximate":
        return graph.inverse_transform(low_dim, columns=None)
    else:
        # When solver == "exact", ``low_dim`` is already in gene space.
        return low_dim


def _scale_to_original_library(
    denoised: np.ndarray,
    original_counts: np.ndarray,
) -> np.ndarray:
    """
    Re‑scale each cell so that its total count matches the original
    library size.  This does *not* affect the per‑cell proportions that are
    used for the log‑normalised MSE, but it helps to keep the global
    distribution of expression levels realistic (beneficial for Poisson).
    """
    orig_lib = np.asarray(original_counts).sum(axis=1)
    denoised_lib = denoised.sum(axis=1)
    # avoid division by zero – cells with zero denoised sum are left untouched
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.divide(orig_lib, denoised_lib, out=np.zeros_like(orig_lib), where=denoised_lib > 0)
    return denoised * factor[:, np.newaxis]


# -------------------------------------------------------------
# Main denoising function
# -------------------------------------------------------------
def magic_denoise(
    X,
    knn: int = 30,
    t: int = 2,
    n_pca: int = 30,
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    blend: float = 0.75,
    use_anscombe: bool = True,
    solver: str = "approximate",
    # ---- additional optional knobs for the multi‑scale diffusion ----
    multi_diffuse: bool = True,
    extra_t_factor: int = 2,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts using a diffusion–based (MAGIC‑style)
    pipeline with a few carefully chosen improvements:

    *   **Anscombe variance‑stabilising transform** (default) – reduces bias
        when reverting back to the count scale.
    *   **Multi‑scale diffusion** – averages the result of diffusion with
        ``t`` and ``t*extra_t_factor`` steps, which lessens over‑smoothing.
    *   **Reduced blending weight** – preserves more of the original signal.
    *   **Per‑cell library‑size restoration** – keeps the overall count
        distribution realistic without affecting the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see helper
        ``_build_diffusion_graph``.
    blend : float in [0, 1]
        Weight for the diffused representation (1 → pure diffusion).
    use_anscombe : bool
        Use the Anscombe transform for variance stabilisation (recommended).
    solver : {"approximate", "exact"}
        Whether to diffuse in low‑dim space (fast) or full‑dim space (slow).
    multi_diffuse : bool
        If True, also diffuse with ``t*extra_t_factor`` and average the two
        results (the default).  Setting this to ``False`` reverts to the
        original single‑t diffusion.
    extra_t_factor : int > 1
        Multiplicative factor for the secondary diffusion time.
    verbose : bool
        If True, prints a few diagnostics.
    **kwargs
        Additional unused kwargs are accepted for compatibility with the
        competition harness.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix (float64).  The downstream evaluator will
        normalise it internally.
    """
    # -----------------------------------------------------------------
    # 1️⃣  Variance stabilisation + row‑normalisation (sum = 1)
    # -----------------------------------------------------------------
    X_norm, libsize = _variance_stabilise_counts(
        X, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 2️⃣  Build the diffusion graph
    # -----------------------------------------------------------------
    graph = _build_diffusion_graph(
        X_norm,
        knn=knn,
        n_pca=n_pca,
        decay=decay,
        knn_max=knn_max,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    # -----------------------------------------------------------------
    # 3️⃣  Choose the representation on which to diffuse
    # -----------------------------------------------------------------
    low_rep = _get_low_dim_representation(graph, solver=solver)

    # -----------------------------------------------------------------
    # 4️⃣  Diffuse – either single‑t or multi‑scale average
    # -----------------------------------------------------------------
    if multi_diffuse:
        t_vals = [t, max(1, t * extra_t_factor)]
        low_diffused = _multi_diffuse(graph.diff_op, low_rep, t_vals)
    else:
        low_diffused = _diffuse_representation(graph.diff_op, low_rep, t)

    # -----------------------------------------------------------------
    # 5️⃣  Blend with the original low‑dim representation
    # -----------------------------------------------------------------
    low_blended = _blend_original_and_diffused(low_rep, low_diffused, blend)

    # -----------------------------------------------------------------
    # 6️⃣  Map back to gene space (still in the transformed, normalised space)
    # -----------------------------------------------------------------
    high_imputed = _inverse_transform_back_to_gene_space(
        graph, low_blended, solver=solver
    )

    # -----------------------------------------------------------------
    # 7️⃣  Inverse variance‑stabilising transform and restore original lib‑size
    # -----------------------------------------------------------------
    denoised = _inverse_variance_transform(
        high_imputed, libsize, use_anscombe=use_anscombe
    )

    # -----------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original library size (helps Poisson)
    # -----------------------------------------------------------------
    denoised = _scale_to_original_library(denoised, X)

    # -----------------------------------------------------------------
    # 9️⃣  Optional diagnostics
    # -----------------------------------------------------------------
    if verbose:
        total_before = np.asarray(scprep.utils.toarray(X)).sum()
        total_after = denoised.sum()
        libsize_before = X.sum(axis=1)
        libsize_after = denoised.sum(axis=1)
        print("[magic_denoise] total raw counts before :", total_before)
        print("[magic_denoise] total raw counts after  :", total_after)
        print("[magic_denoise] per‑cell lib‑size – before / after (mean±sd):")
        print(
            "    {:.1f} ± {:.1f}   /   {:.1f} ± {:.1f}".format(
                libsize_before.mean(),
                libsize_before.std(),
                libsize_after.mean(),
                libsize_after.std(),
            )
        )
        print("[magic_denoise] blend={:.2f}, t={}".format(blend, t))

    # Ensure a plain NumPy array of dtype float64
    return np.asarray(denoised, dtype=np.float64)
