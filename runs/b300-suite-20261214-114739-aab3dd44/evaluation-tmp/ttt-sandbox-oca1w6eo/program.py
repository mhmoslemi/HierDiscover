# EVOLVE-BLOCK-START
"""Stochastic greedy optimiser for a ±1 matrix of order 29.

The algorithm combines:
* a quadratic‑residue structured seed,
* a fast greedy hill‑climber that uses the exact cofactor effect of a flip,
* occasional random perturbations of several entries,
* a time‑limited multi‑restart loop that keeps the best matrix discovered.
"""

import numpy as np
import random, time, math

# ----------------------------------------------------------------------
# Exact integer determinant (Bareiss algorithm)
# ----------------------------------------------------------------------
def det_bareiss(A):
    """Exact determinant of an integer matrix A via the Bareiss algorithm."""
    M = [list(row) for row in A]          # deep copy, mutable
    n = len(M)
    if n == 0:
        return 1
    for k in range(n - 1):
        # Ensure a non‑zero pivot
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    break
            else:
                return 0
        piv = M[k][k]
        prev = M[k - 1][k - 1] if k else 1
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        for i in range(k + 1, n):
            M[i][k] = 0
    return M[-1][-1]

# ----------------------------------------------------------------------
# Structured start based on quadratic residues
# ----------------------------------------------------------------------
def quadratic_residue_start(n):
    """Circulant matrix where entry (i,j) = 1 iff (i‑j) mod n is a quadratic residue."""
    residues = { (i * i) % n for i in range(n) }
    mat = np.empty((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            diff = (i - j) % n
            mat[i, j] = 1 if diff in residues else -1
    return mat

# ----------------------------------------------------------------------
# Cofactor matrix (float) – used for cheap determinant‑change estimates
# ----------------------------------------------------------------------
def _cofactor_matrix(mat):
    """Return cofactor matrix C = (inv(A)·det(A)).T for A=mat (float version)."""
    A = mat.astype(float)
    det = np.linalg.det(A)
    if abs(det) < 1e-15:         # singular or near‑singular
        raise np.linalg.LinAlgError
    invA = np.linalg.inv(A)
    return (invA * det).T, det

# ----------------------------------------------------------------------
# Greedy hill‑climber with a touch of stochasticity
# ----------------------------------------------------------------------
def greedy_optimize(mat, rng, max_steps=3000):
    """Iteratively flip the entry that gives the largest increase in |det|.

    With probability 0.3 a random improving entry is chosen instead of the
    best one, to diversify the search path.
    """
    n = mat.shape[0]
    for _ in range(max_steps):
        try:
            cofactor, det = _cofactor_matrix(mat)
        except np.linalg.LinAlgError:
            # matrix is (near) singular – perform a random flip and continue
            i = rng.randrange(n); j = rng.randrange(n)
            mat[i, j] *= -1
            continue

        # determinant after flipping each entry:
        # new_det = det - 2 * a_ij * C_ij
        delta = -2 * mat * cofactor
        new_det_abs = np.abs(det + delta)
        cur_abs = abs(det)

        # Identify all improving flips
        improving = new_det_abs > cur_abs * (1.0 + 1e-12)
        if not np.any(improving):
            break      # local optimum reached

        if rng.random() < 0.3:
            # pick a random improving entry
            idx = rng.choice(np.flatnonzero(improving))
        else:
            # pick the improving entry with maximal improvement
            idx = np.argmax(new_det_abs)
        i, j = divmod(idx, n)
        mat[i, j] *= -1
    return mat

# ----------------------------------------------------------------------
# Small random perturbation followed by a short greedy refinement
# ----------------------------------------------------------------------
def perturb_and_refine(base, rng, flips=2, greedy_steps=1200):
    """Flip *flips* random entries of *base* and run a short greedy optimisation."""
    n = base.shape[0]
    mat = base.copy()
    for _ in range(flips):
        i = rng.randrange(n); j = rng.randrange(n)
        mat[i, j] *= -1
    return greedy_optimize(mat, rng, max_steps=greedy_steps)

# ----------------------------------------------------------------------
# Main constructor
# ----------------------------------------------------------------------
def construct_hadamard_matrix(n=29):
    """Search for a ±1 matrix of size n with a large absolute determinant."""
    rng = random.Random()
    start_time = time.time()
    time_limit = 460.0                     # seconds – leave a safety margin
    deadline = start_time + time_limit

    # 1️⃣ Structured seed
    structured = quadratic_residue_start(n)

    # 2️⃣ Keep the best matrix seen so far
    best_mat = structured.copy()
    best_det = abs(det_bareiss(best_mat.tolist()))

    # 3️⃣ Multi‑restart loop
    while time.time() < deadline:
        # Choose a fresh starting point
        if rng.random() < 0.22:
            cur = np.random.choice([-1, 1], size=(n, n)).astype(int)
        else:
            cur = best_mat.copy()
            # Occasional tiny nudge
            if rng.random() < 0.48:
                i = rng.randrange(n); j = rng.randrange(n)
                cur[i, j] *= -1

        # Greedy improvement
        cur = greedy_optimize(cur, rng, max_steps=2500)

        # Exact evaluation
        det_cur = abs(det_bareiss(cur.tolist()))
        if det_cur > best_det:
            best_det = det_cur
            best_mat = cur.copy()
            continue   # new champion – go to next outer iteration

        # ---- Deeper exploration from the current best ----
        # Perform a handful of perturbed refinements
        for _ in range(4):
            if time.time() >= deadline:
                break
            pert = perturb_and_refine(best_mat, rng,
                                      flips=rng.randint(1, 4),
                                      greedy_steps=1800)
            det_pert = abs(det_bareiss(pert.tolist()))
            if det_pert > best_det:
                best_det = det_pert
                best_mat = pert.copy()
                break   # new best found – restart outer loop

    return best_mat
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
