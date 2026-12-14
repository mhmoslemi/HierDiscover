# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Utility constructors
# ----------------------------------------------------------------------
def _build_sylvester_hadamard(limit):
    """Build the smallest Sylvester Hadamard matrix of size >= limit."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑compute Sylvester matrices that we will sub‑sample from
_FULL_HAD_32 = _build_sylvester_hadamard(32)
_FULL_HAD_64 = _build_sylvester_hadamard(64)

def _legendre_matrix(p):
    """Legendre (Jacobi) symbol matrix of order p (prime)."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Random independent sign flips of rows and columns (determinant magnitude unchanged)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _random_permuted_equivalent(mat):
    """Apply a random permutation of rows/columns together with sign flips."""
    n = mat.shape[0]
    perm = np.random.permutation(n)
    mat_perm = mat[perm][:, perm]
    return _random_equivalent(mat_perm)

# ----------------------------------------------------------------------
# Local optimisation primitives
# ----------------------------------------------------------------------
def _steepest_ascent(mat, max_iters=None):
    """
    Greedy single‑entry flips using Sherman‑Morrison updates.
    Returns the (potentially) improved matrix and its absolute determinant.
    """
    n = mat.shape[0]
    # initial inverse (float) – fallback to pseudo‑inverse on singularity
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    if max_iters is None:
        max_iters = n * n * 200  # generous default

    recompute_interval = max(1, n)   # re‑factorise every n steps
    tol = 1e-12
    steps = 0

    while steps < max_iters:
        # factor by which determinant would change if entry (i,j) were flipped
        factor = 1.0 - 2.0 * mat * invA.T          # shape (n,n)
        improvement = np.abs(factor) - 1.0        # positive == beneficial
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # flip the selected entry
        mat[i, j] = -a_ij

        # Sherman‑Morrison rank‑one update of the inverse
        alpha = -2.0 * a_ij
        col_i = invA[:, i].copy()
        row_j = invA[j, :].copy()
        denom = f
        if np.abs(denom) < 1e-14:
            # unstable denominator – recompute from scratch
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))
        else:
            invA = invA - (alpha * np.outer(col_i, row_j)) / denom

        steps += 1
        if steps % recompute_interval == 0:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))

    # final determinant (fresh computation)
    try:
        det_val = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        det_val = 0.0
    return mat, det_val


def _pair_flip_opt(mat, cur_det, trials=1200):
    """
    Random double‑flip local search. Attempts `trials` random pairs of flips.
    """
    n = mat.shape[0]
    best_mat = mat
    best_det = cur_det
    for _ in range(trials):
        i1, j1 = random.randrange(n), random.randrange(n)
        i2, j2 = random.randrange(n), random.randrange(n)
        if i1 == i2 and j1 == j2:
            continue
        cand = best_mat.copy()
        cand[i1, j1] = -cand[i1, j1]
        cand[i2, j2] = -cand[i2, j2]
        try:
            det_val = abs(float(np.linalg.det(cand.astype(float))))
        except Exception:
            det_val = 0.0
        if det_val > best_det:
            best_det = det_val
            best_mat = cand
    return best_mat, best_det


def _escape_and_optimize(mat, attempts=6, flips_per_attempt=7):
    """
    Add a handful of random flips, re‑optimise each perturbed matrix,
    and retain the best result.
    """
    best = mat.copy()
    best_det = abs(float(np.linalg.det(best.astype(float))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for __ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = _steepest_ascent(pert, max_iters=n * n * 150)
        pert, val = _pair_flip_opt(pert, val, trials=1000)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large absolute determinant.
    The algorithm mixes deterministic seeds (Legendre symbols, Sylvester sub‑matrices)
    with intensive local search, random perturbations and a final polishing stage.
    """
    # ------------------------------------------------------------------
    # Deterministic seeds
    # ------------------------------------------------------------------
    base_legendre = _legendre_matrix(n).astype(np.int8)          # diagonal = -1
    base_legendre_plus = base_legendre.copy()
    np.fill_diagonal(base_legendre_plus, 1)                     # diagonal = +1

    seed_matrices = [
        base_legendre,
        base_legendre_plus,
    ]

    # ------------------------------------------------------------------
    # Random seeds (purely random ±1 matrices)
    # ------------------------------------------------------------------
    for _ in range(4):
        rnd = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        seed_matrices.append(rnd)

    # ------------------------------------------------------------------
    # Sub‑Hadamard seeds drawn from Sylvester matrices of size 32 and 64
    # ------------------------------------------------------------------
    for full_had in (_FULL_HAD_32, _FULL_HAD_64):
        for _ in range(3):
            rows = random.sample(range(full_had.shape[0]), n)
            cols = random.sample(range(full_had.shape[0]), n)
            sub = full_had[np.ix_(rows, cols)].astype(np.int8)
            seed_matrices.append(sub)

    # ------------------------------------------------------------------
    # Initialise best solution from the deterministic seeds
    # ------------------------------------------------------------------
    best_mat = None
    best_det = -1.0

    for seed in seed_matrices:
        cand = _random_equivalent(seed)               # random row/col sign flips
        cand = cand[np.random.permutation(n)][:, np.random.permutation(n)]  # random permute
        cand, det_val = _steepest_ascent(cand, max_iters=n * n * 150)
        cand, det_val = _pair_flip_opt(cand, det_val, trials=2500)
        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # ------------------------------------------------------------------
    # Main time‑bounded stochastic search
    # ------------------------------------------------------------------
    start_time = time.time()
    time_budget = 470.0   # seconds – leave a safety margin for final polishing

    while time.time() - start_time < time_budget:
        r = random.random()

        # Choose a generation strategy for the candidate matrix
        if r < 0.20:
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.40:
            # Sub‑Hadamard from 32‑ or 64‑Sylvester (choose randomly)
            src = _FULL_HAD_32 if random.random() < 0.5 else _FULL_HAD_64
            rows = random.sample(range(src.shape[0]), n)
            cols = random.sample(range(src.shape[0]), n)
            cand = src[np.ix_(rows, cols)].astype(np.int8)
        elif r < 0.60:
            cand = _random_equivalent(_legendre_matrix(n))
        elif r < 0.80:
            # Perturb the current best solution
            cand = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.10)   # flip 4‑10 % of entries
            flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        else:
            cand = _random_permuted_equivalent(_legendre_matrix(n))

        # Local optimisation pipeline
        cand, det_val = _steepest_ascent(cand, max_iters=n * n * 120)
        cand, det_val = _escape_and_optimize(cand, attempts=4, flips_per_attempt=6)
        cand, det_val = _pair_flip_opt(cand, det_val, trials=1800)

        if det_val > best_det:
            best_det = det_val
            best_mat = cand.copy()

    # ------------------------------------------------------------------
    # Final intensive polishing of the best matrix found
    # ------------------------------------------------------------------
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 300)
    best_mat, _ = _pair_flip_opt(
        best_mat,
        abs(float(np.linalg.det(best_mat.astype(float)))),
        trials=5000,
    )

    return best_mat.astype(np.int8)
# EVOLVE-BLOCK-END


# Fixed API for evaluator
def run_code():
    """
    Run the Hadamard matrix constructor for n=29.
    
    Returns:
        Tuple of (matrix,) where matrix is an (29, 29) array with entries ±1
    """
    matrix = construct_hadamard_matrix(n=29)
    return (matrix,)


if __name__ == "__main__":
    matrix = run_code()[0]
    print(f"Constructed Hadamard matrix of size {matrix.shape[0]}x{matrix.shape[1]}")
    # Calculate determinant for verification
    det_val = np.linalg.det(matrix.astype(float))
    print(f"Determinant: {abs(det_val):.2e}")
