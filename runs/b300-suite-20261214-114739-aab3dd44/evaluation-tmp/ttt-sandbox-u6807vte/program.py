# EVOLVE-BLOCK-START
"""
Construct a 29×29 ±1 matrix with a large absolute determinant via
time‑bounded simulated annealing starting from a quadratic‑residue matrix.
"""

import numpy as np
import random
import time
import math

def construct_hadamard_matrix(n: int = 29):
    """Return an n×n matrix with entries -1 or +1 that (heuristically) maximises |det|.

    The implementation is tuned for n = 29, which is the only size used by the
    evaluator.  It starts from a circulant quadratic‑residue matrix (which already
    has a fairly large determinant) and then performs a simulated‑annealing
    search that flips single entries or pairs of entries.  The search is
    time‑bounded (≈470 s) to keep within the 500 s limit.
    """
    if n != 29:
        # Fallback for other sizes – pure random matrix.
        return np.random.choice([-1, 1], size=(n, n)).astype(int)

    # --------------------------------------------------------------------
    # 1. Base matrix: Legendre (quadratic‑residue) circulant matrix.
    # --------------------------------------------------------------------
    def quadratic_residue_matrix(size: int) -> np.ndarray:
        # Set of non‑zero quadratic residues modulo size.
        residues = {pow(i, 2, size) for i in range(1, size)}
        # Compute (i‑j) mod size for all pairs (i,j).
        diff = (np.arange(size)[:, None] - np.arange(size)[None, :]) % size
        # 1 if the difference is a quadratic residue, else -1.
        return np.where(np.isin(diff, list(residues)), 1.0, -1.0)

    # Helper returning log‑absolute determinant (‑inf for singular matrices).
    def log_abs_det(mat: np.ndarray) -> float:
        sign, ldet = np.linalg.slogdet(mat)
        return -np.inf if sign == 0.0 else ldet

    # Initialise the current matrix and the best‑so‑far matrix.
    cur = quadratic_residue_matrix(n)
    cur_log = log_abs_det(cur)
    best = cur.copy()
    best_log = cur_log

    # --------------------------------------------------------------------
    # 2. Simulated annealing loop (time‑bounded).
    # --------------------------------------------------------------------
    start_time = time.time()
    max_time = 470.0                       # seconds; leaves margin for the wrapper.
    iteration = 0
    stagnation_counter = 0                # counts iterations without improvement.

    while time.time() - start_time < max_time:
        iteration += 1

        # Simple linear cooling from T=1.0 down to 0.001.
        elapsed = time.time() - start_time
        frac = elapsed / max_time
        T = max(0.001, 1.0 - frac)

        # ----------------------------------------------------------------
        # Choose a move: flip one entry (80 %) or flip two distinct entries (20 %).
        # ----------------------------------------------------------------
        if random.random() < 0.8:
            # --- single entry flip -------------------------------------------------
            i = random.randrange(n)
            j = random.randrange(n)
            cur[i, j] = -cur[i, j]
            new_log = log_abs_det(cur)

            delta = new_log - cur_log
            accept = False
            if delta >= 0:
                accept = True
            else:
                # Metropolis criterion.
                if random.random() < math.exp(delta / T):
                    accept = True

            if accept:
                cur_log = new_log
                if new_log > best_log:
                    best_log = new_log
                    best = cur.copy()
                    stagnation_counter = 0
                else:
                    stagnation_counter += 1
            else:
                # Revert the change.
                cur[i, j] = -cur[i, j]

        else:
            # --- double entry flip -----------------------------------------------
            i1 = random.randrange(n)
            j1 = random.randrange(n)
            i2 = random.randrange(n)
            j2 = random.randrange(n)
            # Ensure we are not flipping the same cell twice.
            while i1 == i2 and j1 == j2:
                i2 = random.randrange(n)
                j2 = random.randrange(n)

            cur[i1, j1] = -cur[i1, j1]
            cur[i2, j2] = -cur[i2, j2]
            new_log = log_abs_det(cur)

            delta = new_log - cur_log
            accept = False
            if delta >= 0:
                accept = True
            else:
                if random.random() < math.exp(delta / T):
                    accept = True

            if accept:
                cur_log = new_log
                if new_log > best_log:
                    best_log = new_log
                    best = cur.copy()
                    stagnation_counter = 0
                else:
                    stagnation_counter += 1
            else:
                # Revert both flips.
                cur[i1, j1] = -cur[i1, j1]
                cur[i2, j2] = -cur[i2, j2]

        # ----------------------------------------------------------------
        # Stagnation handling – occasional large perturbation or restart.
        # ----------------------------------------------------------------
        if stagnation_counter >= 20000:
            # Flip ~5 % of the entries at random to shake the state.
            flips = max(1, (n * n) // 20)
            for _ in range(flips):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]
            cur_log = log_abs_det(cur)
            if cur_log > best_log:
                best_log = cur_log
                best = cur.copy()
            stagnation_counter = 0

        # Periodic soft restart every 120 000 iterations.
        if iteration % 120000 == 0:
            # Restart from the structured base with a small random perturbation.
            cur = quadratic_residue_matrix(n)
            # Apply a tiny random mask (≈2 % of entries) to diversify.
            perturb = (n * n) // 50
            for _ in range(perturb):
                ii = random.randrange(n)
                jj = random.randrange(n)
                cur[ii, jj] = -cur[ii, jj]
            cur_log = log_abs_det(cur)

    # Return the best matrix found, cast to integer type.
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
