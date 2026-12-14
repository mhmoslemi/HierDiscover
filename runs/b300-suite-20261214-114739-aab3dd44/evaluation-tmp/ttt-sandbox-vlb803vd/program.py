# EVOLVE-BLOCK-START
import numpy as np
import random
import time

# ----------------------------------------------------------------------
# Helper constructions
# ----------------------------------------------------------------------
def _build_sylvester_hadamard(limit):
    """Construct a Sylvester Hadamard matrix of size at least `limit` (power of 2)."""
    H = np.array([[1]], dtype=np.int8)
    while H.shape[0] < limit:
        H = np.block([[H, H],
                      [H, -H]])
    return H

# Pre‑compute a 32×32 Sylvester Hadamard matrix for sub‑matrix sampling.
_FULL_HAD_32 = _build_sylvester_hadamard(32)

def _legendre_matrix(p):
    """Return the Legendre‑symbol matrix of order p (p must be an odd prime)."""
    residues = {(i * i) % p for i in range(1, p)}
    mat = np.empty((p, p), dtype=np.int8)
    for i in range(p):
        for j in range(p):
            diff = (i - j) % p
            mat[i, j] = 1 if diff in residues else -1
    return mat

def _random_equivalent(mat):
    """Apply independent random sign flips to all rows and columns (preserves |det|)."""
    n = mat.shape[0]
    row_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    col_sign = np.random.choice([-1, 1], size=n).astype(np.int8)
    return (mat * row_sign[:, None] * col_sign[None, :]).astype(np.int8)

def _sub_hadamard(m):
    """Extract a random m×m sub‑matrix from the 32×32 Sylvester matrix."""
    rows = random.sample(range(_FULL_HAD_32.shape[0]), m)
    cols = random.sample(range(_FULL_HAD_32.shape[0]), m)
    return _FULL_HAD_32[np.ix_(rows, cols)].astype(np.int8)

# ----------------------------------------------------------------------
# Local optimisation primitives
# ----------------------------------------------------------------------
def _steepest_ascent(mat, max_iters=None):
    """
    Greedy optimisation: at each step flip the entry that yields the largest
    multiplicative increase in the absolute determinant (using the Sherman‑Morrison
    update for the matrix inverse). Stops when no improving flip exists or after
    `max_iters` steps.
    """
    n = mat.shape[0]
    if max_iters is None:
        max_iters = n * n * 80

    # Initial inverse (float)
    try:
        invA = np.linalg.inv(mat.astype(float))
    except np.linalg.LinAlgError:
        invA = np.linalg.pinv(mat.astype(float))

    recompute_interval = 200     # re‑factorise periodically to avoid drift
    tol = 1e-14
    steps = 0

    while steps < max_iters:
        # factor by which determinant would change if entry (i,j) were flipped
        factor = 1.0 - 2.0 * mat * invA.T
        improvement = np.abs(factor) - 1.0
        max_imp = improvement.max()
        if max_imp <= tol:
            break

        i, j = np.unravel_index(np.argmax(improvement), improvement.shape)
        a_ij = mat[i, j]
        f = factor[i, j]               # denominator for Sherman‑Morrison

        # Flip the entry
        mat[i, j] = -a_ij

        # Update the inverse via Sherman‑Morrison
        if abs(f) < 1e-14:
            # Numerical instability – recompute from scratch
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))
        else:
            alpha = -2.0 * a_ij
            col_i = invA[:, i].copy()
            row_j = invA[j, :].copy()
            invA = invA - (alpha * np.outer(col_i, row_j)) / f

        steps += 1
        if steps % recompute_interval == 0:
            try:
                invA = np.linalg.inv(mat.astype(float))
            except np.linalg.LinAlgError:
                invA = np.linalg.pinv(mat.astype(float))

    # Final determinant (fresh computation, more reliable)
    try:
        final_det = abs(float(np.linalg.det(mat.astype(float))))
    except Exception:
        final_det = 0.0
    return mat, final_det


def _pair_flip_opt(mat, cur_det, trials=1200):
    """
    Try a number of random double‑flips and keep the best improvement.
    This is cheap (no inverse updates) but can polish a locally optimal matrix.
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


def _escape_and_optimize(mat, attempts=5, flips_per_attempt=6):
    """
    Apply a handful of random perturbations (flipping a few entries) and
    re‑optimise each perturbed matrix with steepest ascent followed by a
    short pair‑flip polishing.
    """
    best = mat.copy()
    best_det = abs(float(np.linalg.det(mat.astype(float))))
    n = mat.shape[0]
    for _ in range(attempts):
        pert = best.copy()
        for __ in range(flips_per_attempt):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        pert, val = _steepest_ascent(pert)
        pert, val = _pair_flip_opt(pert, val, trials=500)
        if val > best_det:
            best, best_det = pert, val
    return best, best_det

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """
    Heuristic construction of an n×n ±1 matrix with a large absolute determinant.
    The routine mixes deterministic seeds (Legendre symbol matrix, Sylvester
    sub‑matrices) with intensive stochastic local search.
    """
    start_time = time.time()

    # Deterministic Legendre seeds (two diagonal variants)
    _LEGENDRE = _legendre_matrix(n).astype(np.int8)
    _LEGENDRE_PLUS = _LEGENDRE.copy()
    np.fill_diagonal(_LEGENDRE_PLUS, 1)

    # Best solution trackers
    best_mat = None
    best_det = -1.0

    # ------------------------------------------------------------------
    # Optimise the two Legendre seeds (fast, cheap)
    # ------------------------------------------------------------------
    for seed in (_LEGENDRE, _LEGENDRE_PLUS):
        mat, det = _steepest_ascent(seed.copy())
        mat, det = _pair_flip_opt(mat, det, trials=2500)
        if det > best_det:
            best_det, best_mat = det, mat.copy()

    # ------------------------------------------------------------------
    # Main time‑bounded stochastic search
    # ------------------------------------------------------------------
    # Allow the bulk of the runtime for explorative attempts.
    time_budget = 460.0            # leave ~40 s for final polishing
    while time.time() - start_time < time_budget:
        r = random.random()
        # Choose a base construction strategy
        if r < 0.18:
            # Purely random matrix
            cand = np.random.choice([-1, 1], size=(n, n)).astype(np.int8)
        elif r < 0.35:
            # Random 29×29 sub‑matrix of a 32×32 Sylvester Hadamard matrix
            cand = _sub_hadamard(n)
        elif r < 0.55:
            # Random sign‑equivalent of the Legendre matrix
            cand = _random_equivalent(_LEGENDRE)
        elif r < 0.75 and best_mat is not None:
            # Perturb the current best solution (moderate number of flips)
            cand = best_mat.copy()
            flip_frac = random.uniform(0.05, 0.12)      # 5‑12 % of entries
            num_flips = max(1, int(flip_frac * n * n))
            idxs = random.sample(range(n * n), num_flips)
            for idx in idxs:
                i = idx // n
                j = idx % n
                cand[i, j] = -cand[i, j]
        else:
            # Slightly jittered Legendre (different row/column signs)
            cand = _random_equivalent(_LEGENDRE)

        # Local greedy optimisation (moderate budget)
        cand, det_val = _steepest_ascent(cand, max_iters=n * n * 100)

        # Fine‑grained double‑flip polishing
        cand, det_val = _pair_flip_opt(cand, det_val, trials=3000)

        # Occasionally perform a small escape‑and‑re‑optimise cycle
        if random.random() < 0.12:
            cand, det_val = _escape_and_optimize(cand, attempts=3, flips_per_attempt=7)

        if det_val > best_det:
            best_det, best_mat = det_val, cand.copy()

    # ------------------------------------------------------------------
    # Final intensive polishing of the best matrix found
    # ------------------------------------------------------------------
    best_mat, _ = _steepest_ascent(best_mat, max_iters=n * n * 250)
    best_mat, _ = _pair_flip_opt(best_mat,
                                 abs(float(np.linalg.det(best_mat.astype(float)))),
                                 trials=6000)

    # Ensure correct integer type before returning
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
