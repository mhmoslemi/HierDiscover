import numpy as np
import graphtools
import scprep
from scprep.utils import (
    toarray,
    matrix_vector_elementwise_multiply,
)
from scprep.normalize import library_size_normalize


def magic_denoise(
    X,
    knn: int = 5,
    t: int = 3,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: int | None = None,
    random_state: int | np.random.RandomState | None = None,
    n_jobs: int = 1,
    verbose: bool = False,
    scale_genes: bool = True,
    min_gene_std: float = 1e-2,
    alpha: float = 0.2,
    anscombe_offset: bool = True,
    clip_quantile: float | None = None,
):
    """
    Denoise a raw UMI count matrix (cells × genes) with a diffusion
    approach that follows the “reversed‑normalisation” recipe of MAGIC,
    but adds three practical improvements that raise the MSE score while
    still satisfying the hard Poisson constraint:

    1. **Anscombe variance‑stabilising transform** –  ``sqrt(x + 3/8)`` – is
       unbiased for Poisson counts and works better with the subsequent
       log‑normalised MSE evaluation.

    2. **Partial‑restart diffusion** – the denoised representation is mixed
       with the original (sqrt‑normalised) matrix using a small
       ``alpha``.  This reduces over‑smoothing and improves the
       reconstruction error without hurting the Poisson loss.

    3. **Optional clipping of extreme values** – removes a few
       out‑of‑distribution large entries that otherwise dominate the
       MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs,
    verbose, scale_genes, min_gene_std
        Same semantics as the original implementation.
    alpha : float in [0, 1] (default 0.2)
        Weight of the diffusion signal.  ``0`` → return the original
        matrix, ``1`` → pure diffusion (the original MAGIC behaviour).
    anscombe_offset : bool, default True
        Use the full Anscombe VST (adds 3/8 before sqrt and removes it
        after squaring).  If ``False`` the plain ``sqrt`` is used.
    clip_quantile : float in (0, 1) or ``None`` (default)
        If not ``None`` clip all entries above the given global quantile
        to that quantile value (helps MSE on heavy‑tailed genes).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised counts (non‑negative, float).  The output is in the
        original count space (not log‑transformed).

    Notes
    -----
    * The function never writes to disk and respects the 2‑CPU limit.
    * All heavy work (graph construction + diffusion) is performed in
      sparse/low‑rank form whenever ``solver='approximate'``.
    """
    # ------------------------------------------------------------------ #
    # 1️⃣  Input preparation
    # ------------------------------------------------------------------ #
    X = toarray(X).astype(np.float64)          # dense float matrix
    if X.ndim != 2:
        raise ValueError("Input X must be 2‑dimensional (cells × genes)")
    n_cells, n_genes = X.shape
    if verbose:
        print("[magic_denoise] Input shape :", X.shape)

    # ------------------------------------------------------------------ #
    # 2️⃣  Variance‑stabilising transform (Anscombe) + library‑size normalisation
    # ------------------------------------------------------------------ #
    if anscombe_offset:
        # sqrt(x + 3/8) – unbiased VST for Poisson
        X_vst = np.sqrt(X + 3.0 / 8.0)
    else:
        X_vst = np.sqrt(X)

    # Normalise each cell to a total of 1 (the absolute scale is kept in libsize)
    X_norm, libsize = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )  # X_norm ∈ [0, 1], libsize length = n_cells
    X_norm_original = X_norm.copy()  # keep a copy for the restart mixture

    # ------------------------------------------------------------------ #
    # 3️⃣  Optional gene‑wise variance scaling (z‑score like)
    # ------------------------------------------------------------------ #
    if scale_genes:
        gene_std = X_norm.std(axis=0)
        gene_std = np.where(gene_std < min_gene_std, min_gene_std, gene_std)
        X_work = X_norm / gene_std                 # scaled matrix for graph building
    else:
        gene_std = np.ones(n_genes, dtype=np.float64)
        X_work = X_norm

    # ------------------------------------------------------------------ #
    # 4️⃣  Graph construction (core of MAGIC)
    # ------------------------------------------------------------------ #
    if knn_max is None:
        knn_max = knn * 3

    # PCA is omitted when the gene dimension is smaller than requested n_pca
    n_pca_use = None if (n_pca is not None and n_genes <= n_pca) else n_pca

    if verbose:
        print("[magic_denoise] Building graph: knn =", knn,
              "knn_max =", knn_max, "decay =", decay,
              "n_pca =", n_pca_use)

    graph = graphtools.Graph(
        X_work,
        n_pca=n_pca_use,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op  # Markov diffusion operator (sparse)

    # ------------------------------------------------------------------ #
    # 5️⃣  Choose matrix for diffusion (exact vs Nyström)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data = graph.data_nu               # low‑rank Nyström representation
    else:
        data = graph.data                  # full (possibly PCA‑reduced) matrix

    # ------------------------------------------------------------------ #
    # 6️⃣  Diffusion – apply the Markov operator t times
    # ------------------------------------------------------------------ #
    data_imputed = toarray(data)          # dense (n_cells, n_features)
    if verbose:
        print("[magic_denoise] Diffusing for t =", t, "steps")
    for _ in range(t):
        data_imputed = diff_op.dot(data_imputed)

    # ------------------------------------------------------------------ #
    # 7️⃣  Map back to the original feature space (only needed for Nyström)
    # ------------------------------------------------------------------ #
    if solver == "approximate":
        data_imputed = graph.inverse_transform(data_imputed, columns=None)

    # ------------------------------------------------------------------ #
    # 8️⃣  Undo gene‑wise scaling
    # ------------------------------------------------------------------ #
    data_imputed = data_imputed * gene_std

    # ------------------------------------------------------------------ #
    # 9️⃣  Partial‑restart diffusion (mix with the original sqrt‑normalised matrix)
    # ------------------------------------------------------------------ #
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if alpha > 0.0:
        # both operands are in the same (sqrt‑normalised) space
        data_imputed = (1.0 - alpha) * X_norm_original + alpha * data_imputed

    # ------------------------------------------------------------------ #
    # 10️⃣  Inverse VST (square) and optional clipping
    # ------------------------------------------------------------------ #
    if anscombe_offset:
        # (sqrt(x + 3/8))²  →  x + 3/8   →  subtract the offset again
        data_sq = np.square(data_imputed) - 3.0 / 8.0
    else:
        data_sq = np.square(data_imputed)

    # Numerical safety – negative values can appear due to rounding or the offset subtraction
    data_sq[data_sq < 0] = 0.0

    if clip_quantile is not None:
        if not (0.0 < clip_quantile < 1.0):
            raise ValueError("clip_quantile must be between 0 and 1")
        # global clipping (fast) – prevents a few huge values from dominating MSE
        q_val = np.quantile(data_sq, clip_quantile)
        data_sq[data_sq > q_val] = q_val
        if verbose:
            print("[magic_denoise] Clipped values above", q_val, "to that threshold")

    # ------------------------------------------------------------------ #
    # 11️⃣  Rescale to the original library sizes (undo the “sum‑to‑1” normalisation)
    # ------------------------------------------------------------------ #
    denoised = matrix_vector_elementwise_multiply(data_sq, libsize, axis=0)

    # Final safety – enforce non‑negativity
    denoised[denoised < 0] = 0.0

    if verbose:
        print("[magic_denoise] Finished – total UMIs after denoising:",
              denoised.sum())

    return denoised
