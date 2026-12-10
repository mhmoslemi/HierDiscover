import numpy as np
import graphtools
import scprep
from scprep.normalize import library_size_normalize
from typing import Optional

def _select_genes_by_counts(X: np.ndarray, min_counts: int) -> np.ndarray:
    """
    Return a boolean mask selecting genes that are expressed in at
    least ``min_counts`` cells.
    """
    if min_counts <= 0:
        return np.ones(X.shape[1], dtype=bool)
    # number of cells where the raw count > 0
    n_cells_per_gene = (X > 0).sum(axis=0)
    return n_cells_per_gene >= min_counts


def magic_denoise(
    X,
    *,
    knn: int = 20,
    t: int = 2,
    n_pca: int = 50,
    solver: str = "approximate",
    decay: float = 1.0,
    knn_max: Optional[int] = None,
    random_state: Optional[int] = None,
    n_jobs: int = 2,
    beta: float = 0.9,
    min_val: float = 0.0,
    bias: float = 3.0 / 8.0,               # Anscombe VST bias term
    min_gene_counts: int = 10,            # filter low‑info genes for the graph
    verbose: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Denoise raw UMI count matrix with a MAGIC‑style diffusion,
    using a variance‑stabilising (Anscombe) transform and the
    “reverse‑normalisation” ordering that is known to give the best
    Poisson loss.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer UMI counts.
    knn, t, n_pca, solver, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.
    beta : float in (0, 1]
        Linear mixing weight between the diffused signal and the
        original normalised matrix (beta=1 ⇒ pure diffusion).
    min_val : float, default 0
        Minimal value after the final inverse‑VST step.
    bias : float, default 3/8
        Bias term of the Anscombe transform (sqrt(x + 3/8)).
    min_gene_counts : int, default 10
        Keep only genes expressed in at least this many cells when
        constructing the diffusion graph.
    verbose : bool, default False
        Print a few diagnostics.

    Returns
    -------
    denoised_X : ndarray, shape (n_cells, n_genes)
        Denoised count matrix (floating point, non‑negative).
    """

    # ------------------------------------------------------------------
    # 1️⃣  Load data and cast to dense float64
    # ------------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64)   # (cells, genes)

    # ------------------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform
    # ------------------------------------------------------------------
    # sqrt(x + bias) is approximately variance‑stabilising for Poisson data
    X_vst = np.sqrt(X_arr + bias)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑wise library‑size normalisation (reverse order!)
    # ------------------------------------------------------------------
    # each cell becomes a probability vector (row sum = 1)
    X_norm, libsize_vst = library_size_normalize(
        X_vst, rescale=1.0, return_library_size=True
    )   # libsize_vst is the original row‑sum of the VST data

    # ------------------------------------------------------------------
    # 4️⃣  Build the diffusion graph on a reduced gene set
    # ------------------------------------------------------------------
    gene_mask = _select_genes_by_counts(X_arr, min_gene_counts)
    if verbose:
        n_sel = gene_mask.sum()
        print("[magic_denoise] Keeping {} / {} genes for graph".format(
            n_sel, X_arr.shape[1]))
    X_for_graph = X_norm[:, gene_mask]

    if knn_max is None:
        knn_max = knn * 3

    graph = graphtools.Graph(
        X_for_graph,
        n_pca=n_pca if X_for_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op      # (cells × cells) sparse matrix

    # ------------------------------------------------------------------
    # 5️⃣  Choose the data representation compatible with the solver
    # ------------------------------------------------------------------
    if solver == "approximate":
        # Nyström approximation (low‑rank)
        data = graph.data_nu                     # (cells × n_components)
    else:
        # Exact diffusion on the full normalised matrix
        data = scprep.utils.to_array_or_spmatrix(graph.data)

    # Keep a copy of the *original* normalised data for later mixing.
    data_original = data.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the signal (t successive multiplications)
    # ------------------------------------------------------------------
    for _ in range(t):
        data = diff_op.dot(data)

    # ------------------------------------------------------------------
    # 7️⃣  Linear mixing with the original normalised matrix
    # ------------------------------------------------------------------
    if beta < 1.0:
        data = beta * data + (1.0 - beta) * data_original

    # ------------------------------------------------------------------
    # 8️⃣  If we used the Nyström approximation, map back to full space
    # ------------------------------------------------------------------
    if solver == "approximate":
        data = graph.inverse_transform(data, columns=None)

    # At this point `data` has the same shape as X_norm,
    # each row still sums to 1.

    # ------------------------------------------------------------------
    # 9️⃣  Undo the reverse‑normalisation (multiply by the VST library size)
    # ------------------------------------------------------------------
    # Broadcasting: (cells, genes) * (cells, 1)
    data_rescaled = data * libsize_vst[:, None]

    # ------------------------------------------------------------------
    # 🔟  Inverse the Anscombe transform
    # ------------------------------------------------------------------
    denoised = np.square(data_rescaled) - bias

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – clip negatives and enforce a floor
    # ------------------------------------------------------------------
    np.maximum(denoised, min_val, out=denoised)

    if verbose:
        print("[magic_denoise]  input shape :", X_arr.shape)
        print("[magic_denoise]  non‑zero fraction :", np.count_nonzero(denoised) / denoised.size)
        print("[magic_denoise]  row‑wise mean library size (raw):",
              X_arr.sum(axis=1).mean())
        print("[magic_denoise]  row‑wise mean after denoising:",
              denoised.sum(axis=1).mean())

    return denoised
