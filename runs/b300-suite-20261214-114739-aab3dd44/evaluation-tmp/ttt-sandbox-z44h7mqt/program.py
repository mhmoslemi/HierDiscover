# EVOLVE-BLOCK-START
"""Heuristic construction of a ±1 matrix of order 29 with a large determinant.

The algorithm combines:
1. A structured initial matrix based on quadratic residues (Paley‐type matrix).
2. Determinant‑increasing greedy steepest‑ascent steps using the exact
   determinant‑change formula (det' = det·(1‑2·a_ij·(A^{-1})_{j,i})).
3. Iterated local search: after reaching a local optimum the matrix is
   perturbed by a few random sign flips and the greedy ascent is repeated.
The whole search runs for roughly 470 s (leaving a safety margin) and the
best matrix found is returned as an int array with entries –1 or +1.
"""

import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n: int = 29):
    # The evaluator only uses n = 29, but keep a simple fallback.
    if n != 29:
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # --------------------------------------------------------------------
    # Helper utilities
    # --------------------------------------------------------------------
    def logdet(mat: np.ndarray) -> float:
        """Log‑absolute determinant, –inf if singular."""
        sign, l = np.linalg.slogdet(mat)
        return l if sign != 0 else -np.inf

    def quadratic_residue_matrix(size: int) -> np.ndarray:
        """Paley‑type ±1 matrix built from quadratic residues modulo a prime."""
        residues = {pow(i, 2, size) for i in range(1, size)}
        mat = np.empty((size, size), dtype=np.float64)
        for i in range(size):
            for j in range(size):
                diff = (i - j) % size
                mat[i, j] = 1.0 if diff in residues else -1.0
        return mat

    # --------------------------------------------------------------------
    # Greedy steepest‑ascent improvement using the exact determinant update.
    # --------------------------------------------------------------------
    def local_optimum(mat_int: np.ndarray) -> np.ndarray:
        """Starting from mat_int, repeatedly flip the single entry that yields
        the largest multiplicative increase in |det| until no improvement is
        possible.  Returns the improved integer matrix."""
        mat_float = mat_int.astype(np.float64)

        while True:
            try:
                inv = np.linalg.inv(mat_float)
            except np.linalg.LinAlgError:
                # Singular – cannot improve further via this formula.
                break

            best_factor = 1.0
            best_pos = None

            # Scan all entries for the best improvement factor.
            for i in range(n):
                row = mat_float[i]
                for j in range(n):
                    a = row[j]
                    # factor = |1 - 2*a*(A^{-1})_{j,i}|
                    factor = abs(1.0 - 2.0 * a * inv[j, i])
                    if factor > best_factor + 1e-12:
                        best_factor = factor
                        best_pos = (i, j)

            if best_pos is None:
                # No single‑entry flip can increase |det| any more.
                break

            i, j = best_pos
            # Apply the improving flip.
            mat_float[i, j] = -mat_float[i, j]
            mat_int[i, j] = -mat_int[i, j]

        return mat_int

    # --------------------------------------------------------------------
    # Main iterative search: greedy ascent + occasional random perturbation.
    # --------------------------------------------------------------------
    start_time = time.time()
    max_time = 470.0            # safety margin before the 500 s global limit

    # Initial matrix (structured) – start from a reasonably good point.
    cur_int = quadratic_residue_matrix(n).astype(np.int8)

    best_int = None
    best_log = -np.inf

    while time.time() - start_time < max_time:
        # 1. Ascend to a local optimum from the current matrix.
        cur_int = local_optimum(cur_int)

        # 2. Record the best matrix seen so far.
        cur_log = logdet(cur_int.astype(float))
        if cur_log > best_log:
            best_log = cur_log
            best_int = cur_int.copy()

        # If time is up, exit before the perturbation.
        if time.time() - start_time >= max_time:
            break

        # 3. Perturb the current matrix by flipping a few random entries.
        #    This helps the search escape the basin of the current local optimum.
        pert = cur_int.copy()
        # Number of random flips: 1‑5 (chosen randomly each round).
        flips = random.randint(1, 5)
        for _ in range(flips):
            i = random.randrange(n)
            j = random.randrange(n)
            pert[i, j] = -pert[i, j]
        cur_int = pert

    # If, for any reason, we never found a matrix (should not happen), fall back.
    if best_int is None:
        best_int = np.random.choice([-1, 1], size=(n, n)).astype(int)

    # Return the best integer matrix (dtype int, values ±1).
    return best_int.astype(int)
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
