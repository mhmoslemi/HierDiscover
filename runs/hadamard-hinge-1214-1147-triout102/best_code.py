# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Utility constructors
# ----------------------------------------------------------------------
def _build_sylvester_hadamard(limit=32):
    """Construct the Sylvester Hadamard matrix of size at least `limit`."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

_FULL_HAD_32 = _build_sylvester_hadamard(32)   # 32×32 Sylvester matrix


def _legendre_matrix(p):
    """Legendre‑symbol matrix of order p (prime), diagonal = -1."""
    # quadratic residues modulo p (excluding 0)
    qr = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in qr else -1
    return mat


def _random_equivalent(mat):
    """Random row/col sign flips + permutations (determinant magnitude unchanged)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    perm_rows = np.random.permutation(n)
    perm_cols = np.random.permutation(n)
    new_mat = mat[perm_rows][:, perm_cols]
    new_mat = (new_mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)
    return new_mat


def _sub_hadamard(m):
    """Random m×m submatrix taken from the 32×32 Sylvester Hadamard matrix."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)


# ----------------------------------------------------------------------
# Core optimisation: steepest ascent using Sherman‑Morrison updates
# ----------------------------------------------------------------------
def _steepest_ascent(mat, max_iters=None, recompute_interval=150):
    """
    Greedy hill climbing: repeatedly flip the single entry that yields the
    largest multiplicative increase in |det|.  Returns the improved matrix and
    the absolute determinant (computed freshly at the end).
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 100                 # generous upper bound

    A = mat.astype(float)
    try:
        invA = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        # Singular start – fall back to a zero determinant result
        return mat, 0.0

    cur_det = float(np.linalg.det(A))
    if cur_det == 0.0:
        cur_det = 0.0

    tol = 1e-12
    steps = 0

    for _ in range(max_iters):
        # factor[i,j] = 1 - 2 * a_ij * (A^{-1})_{j,i}
        factor = 1.0 - 2.0 * mat * invA.T               # shape (n,n)
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]

        # Flip entry (i,j)
        mat[i, j] = -a_ij
        cur_det *= f

        # Sherman‑Morrison rank‑1 update of the inverse
        delta = -2.0 * a_ij                         # change added to A_{ij}
        col_i = invA[:, i].copy()
        row_j = invA[j, :].copy()
        denom = f
        if abs(denom) < 1e-14:
            # Numerical trouble – recompute from scratch
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break
        else:
            invA = invA - (delta * np.outer(col_i, row_j)) / denom

        steps += 1
        if steps % recompute_interval == 0:
            # Periodically re‑condition to avoid drift
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                break

    # Final clean determinant
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det


# ----------------------------------------------------------------------
# Escape routine: random perturbations + re‑optimisation
# ----------------------------------------------------------------------
def _escape_and_optimize(mat, attempts=10, flips_per_attempt=6):
    """
    Apply a handful of random perturbations to `mat`, re‑optimise each
    perturbed version with steepest ascent, and keep the best outcome.
    """
    best_mat = mat
    best_val = abs(float(np.linalg.det(mat.astype(float))))
    n = mat.shape[0]

    for _ in range(attempts):
        pert = best_mat.copy()
        for _ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]

        pert, val = _steepest_ascent(pert)
        if val > best_val:
            best_val = val
            best_mat = pert.copy()

    return best_mat, best_val


# ----------------------------------------------------------------------
# Public constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large determinant.
    The search mixes:
      * Legendre‑symbol seed (for n = 29)
      * Random Sylvester sub‑matrix seed
      * Pure random seed
      * Randomly signed/permuted Legendre equivalents
      * Perturbations of the current best solution
    Each candidate is refined by steepest‑ascent hill climbing and occasional
    escape moves.
    """
    # Base seed
    if n == 29:
        base = _legendre_matrix(n)
    else:
        base = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)

    # Optimise the Legendre seed first
    cur_mat, cur_det_val = _steepest_ascent(base.copy())
    best_mat = cur_mat.copy()
    best_det_val = cur_det_val

    start_time = time.time()
    time_budget = 460.0          # seconds, leaves safety margin

    # Probabilities for the next start matrix
    prob_random = 0.20
    prob_sub = 0.20
    prob_equiv = 0.25
    # Remaining probability → perturb the best solution found so far

    while time.time() - start_time < time_budget:
        r = random.random()
        if r < prob_random:
            # Completely random start
            mat = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < prob_random + prob_sub:
            # Random sub‑Hadamard start
            mat = _sub_hadamard(n)
        elif r < prob_random + prob_sub + prob_equiv:
            # Legendre matrix with random signs and permutations
            mat = _random_equivalent(_legendre_matrix(n))
        else:
            # Perturb the best solution so far
            mat = best_mat.copy()
            flip_frac = random.uniform(0.04, 0.10)   # 4‑10 % of entries
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                mat[i, j] = -mat[i, j]

        # Refine candidate with steepest ascent
        mat, det_val = _steepest_ascent(mat)

        # Escape step: random perturbations + another refinement
        mat, det_val = _escape_and_optimize(mat, attempts=8, flips_per_attempt=5)

        if det_val > best_det_val:
            best_det_val = det_val
            best_mat = mat.copy()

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
