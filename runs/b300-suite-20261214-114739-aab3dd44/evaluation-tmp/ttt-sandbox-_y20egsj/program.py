# EVOLVE-BLOCK-START
"""
Enhanced simulated‑annealing + local search for a 29×29 ±1 matrix
with a large determinant.  The algorithm starts from a quadratic‑residue
matrix (a strong deterministic baseline) and then performs a time‑bounded
search consisting of:

* Single‑entry sign flips (most common move).
* Simultaneous row‑and‑column flips (flips an entire row and an entire
  column while leaving their intersection unchanged – a move that can
  change the absolute determinant).
* Occasional random restarts to escape plateaus.
* A final greedy hill‑climbing phase that eliminates any remaining
  improving single‑entry flips.

All matrices are kept as ``float64`` during the search for fast
`numpy.linalg.slogdet` evaluation; the best matrix is returned as an
integer array of ‑1/​+1 entries.
"""

import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n=29):
    """Return an n×n ±1 matrix (dtype int) with a large absolute determinant.

    The implementation is tuned for n=29 (the only size used by the evaluator).
    For other sizes a simple random matrix is returned.
    """
    if n != 29:
        # Fallback for unexpected sizes
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # ----------------------------------------------------------------------
    # 1. Structured starting point using the quadratic‑residue matrix
    # ----------------------------------------------------------------------
    def quadratic_residue_matrix(size):
        """Quadratic‑residue (Legendre‑symbol) matrix for a prime size."""
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=np.float64)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1.0 if diff in residues else -1.0
        return mat

    cur = quadratic_residue_matrix(n)          # current working matrix (float)
    best = cur.copy()                          # best matrix seen so far (float)

    def logabs_det(mat):
        """Log‑absolute determinant; –inf if singular."""
        sign, logabs = np.linalg.slogdet(mat)
        return -np.inf if sign == 0 else logabs

    cur_log = logabs_det(cur)                  # log‑abs‑det of current matrix
    best_log = cur_log                         # log‑abs‑det of best matrix

    # ----------------------------------------------------------------------
    # 2. Time‑bounded simulated annealing
    # ----------------------------------------------------------------------
    start_time = time.time()
    max_time = 460.0                           # seconds (leaves buffer for cleanup)
    T0 = 2.0                                   # initial temperature
    iteration = 0

    while time.time() - start_time < max_time:
        iteration += 1
        elapsed = time.time() - start_time
        # Linear cooling schedule (never below a tiny epsilon)
        T = max(1e-12, T0 * (1.0 - elapsed / max_time))

        # --------------------------------------------------------------
        # Move selection
        # --------------------------------------------------------------
        move_type = random.random()
        if move_type < 0.80:
            # ---- Single entry flip ------------------------------------------------
            i = random.randrange(n)
            j = random.randrange(n)
            cur[i, j] = -cur[i, j]
            new_log = logabs_det(cur)

            # Metropolis acceptance
            if new_log >= cur_log or random.random() < math.exp((new_log - cur_log) / T):
                cur_log = new_log
                if new_log > best_log:
                    best_log = new_log
                    best = cur.copy()
            else:
                # revert
                cur[i, j] = -cur[i, j]

        else:
            # ---- Simultaneous row+column flip ------------------------------------
            i = random.randrange(n)
            j = random.randrange(n)
            # Flip entire row i and column j; the intersection (i,j) stays unchanged
            cur[i, :] = -cur[i, :]
            cur[:, j] = -cur[:, j]

            new_log = logabs_det(cur)

            if new_log >= cur_log or random.random() < math.exp((new_log - cur_log) / T):
                cur_log = new_log
                if new_log > best_log:
                    best_log = new_log
                    best = cur.copy()
            else:
                # revert both flips
                cur[i, :] = -cur[i, :]
                cur[:, j] = -cur[:, j]

        # --------------------------------------------------------------
        # Occasional random restart (helps to leave deep plateaus)
        # --------------------------------------------------------------
        if iteration % 20000 == 0 and random.random() < 0.15:
            cur = np.random.choice([-1.0, 1.0], size=(n, n))
            cur_log = logabs_det(cur)

        # --------------------------------------------------------------
        # Periodic aggressive local improvement (lightweight hill‑climb)
        # --------------------------------------------------------------
        if iteration % 50000 == 0:
            # Attempt up to a few passes of single‑flip improvements
            for _ in range(3):
                improved = False
                # random ordering of positions for a fresh perspective
                positions = list(range(n * n))
                random.shuffle(positions)
                for pos in positions:
                    i = pos // n
                    j = pos % n
                    cur[i, j] = -cur[i, j]
                    new_log = logabs_det(cur)
                    if new_log > cur_log:
                        cur_log = new_log
                        if new_log > best_log:
                            best_log = new_log
                            best = cur.copy()
                        improved = True
                        break
                    else:
                        # revert
                        cur[i, j] = -cur[i, j]
                if not improved:
                    break  # no further gain in this pass

    # ----------------------------------------------------------------------
    # 3. Final greedy hill climbing (deterministic cleanup)
    # ----------------------------------------------------------------------
    # Start from the best matrix found; try any single‑entry flip that improves.
    cur = best.copy()
    cur_log = best_log
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(n):
                cur[i, j] = -cur[i, j]
                new_log = logabs_det(cur)
                if new_log > cur_log:
                    cur_log = new_log
                    best = cur.copy()
                    best_log = new_log
                    improved = True
                    # keep the change and continue scanning from the beginning
                    break
                else:
                    cur[i, j] = -cur[i, j]   # revert
            if improved:
                break

    # Return as integer matrix with entries exactly -1 or +1
    return best.astype(int)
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
