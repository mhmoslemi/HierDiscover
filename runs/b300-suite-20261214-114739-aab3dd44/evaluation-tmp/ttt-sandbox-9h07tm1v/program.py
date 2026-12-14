# EVOLVE-BLOCK-START
import numpy as np
import random
import time

def construct_hadamard_matrix(n=29):
    """
    Construct a ±1 matrix of size n (default 29) with a maximised determinant.
    Uses a Legendre‑symbol based initial matrix and a combination of greedy
    single‑flip, pair‑flip and random perturbation local search within a time
    budget. The best matrix encountered is returned.
    """
    size = n

    # ---------- Initial matrix: Legendre (quadratic‑residue) construction ----------
    # For a prime order p≡1 (mod 4) the set of quadratic residues gives a good starter.
    residues = set(pow(i, 2, size) for i in range(1, size))
    residues.discard(0)
    mat = np.empty((size, size), dtype=int)
    for i in range(size):
        for j in range(size):
            if i == j:
                mat[i, j] = 1
            else:
                diff = (i - j) % size
                mat[i, j] = 1 if diff in residues else -1

    # Helper: log‑absolute determinant (stable, fast)
    def logabs_det(m):
        """Return log(|det(m)|); -inf if singular."""
        sign, logabs = np.linalg.slogdet(m.astype(float))
        return -float('inf') if sign == 0 else logabs

    # Keep the best matrix seen so far
    best_mat = mat.copy()
    best_log = logabs_det(best_mat)

    # Working matrix
    cur_mat = best_mat.copy()
    cur_log = best_log

    start_time = time.time()
    TIME_BUDGET = 470.0   # seconds, leaving margin for final evaluation

    # Parameters for the search
    pair_flip_trials = 30       # number of random double‑flip attempts per outer iteration
    small_perturb = 5           # number of random single flips when stuck
    restart_prob = 0.04         # probability to restart from the current best

    # Main optimisation loop
    while time.time() - start_time < TIME_BUDGET:
        # ---- Greedy pass: try flipping every entry once (random order) ----
        improved = False
        indices = [(i, j) for i in range(size) for j in range(size)]
        random.shuffle(indices)

        for i, j in indices:
            # flip a single entry
            cur_mat[i, j] = -cur_mat[i, j]
            new_log = logabs_det(cur_mat)

            if new_log > cur_log:
                # keep the improvement
                cur_log = new_log
                improved = True
                if new_log > best_log:
                    best_log = new_log
                    best_mat = cur_mat.copy()
            else:
                # revert
                cur_mat[i, j] = -cur_mat[i, j]

        # ---- Pair flips: try flipping two entries simultaneously ----
        for _ in range(pair_flip_trials):
            i1, j1 = random.randrange(size), random.randrange(size)
            i2, j2 = random.randrange(size), random.randrange(size)
            # ensure distinct positions
            while i2 == i1 and j2 == j1:
                i2, j2 = random.randrange(size), random.randrange(size)

            cur_mat[i1, j1] = -cur_mat[i1, j1]
            cur_mat[i2, j2] = -cur_mat[i2, j2]
            new_log = logabs_det(cur_mat)

            if new_log > cur_log:
                cur_log = new_log
                improved = True
                if new_log > best_log:
                    best_log = new_log
                    best_mat = cur_mat.copy()
            else:
                # revert both flips
                cur_mat[i1, j1] = -cur_mat[i1, j1]
                cur_mat[i2, j2] = -cur_mat[i2, j2]

        # ---- If no improvement, apply a small random perturbation ----
        if not improved:
            flips = []
            for _ in range(small_perturb):
                ii = random.randrange(size)
                jj = random.randrange(size)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
                flips.append((ii, jj))
            cur_log = logabs_det(cur_mat)
            if cur_log == -float('inf'):
                # revert the perturbation if it made the matrix singular
                for ii, jj in flips:
                    cur_mat[ii, jj] = -cur_mat[ii, jj]
                cur_log = logabs_det(cur_mat)

        # ---- Occasionally restart from the best matrix with a fresh perturbation ----
        if random.random() < restart_prob:
            cur_mat = best_mat.copy()
            cur_log = best_log
            # apply a moderate random perturbation to escape the basin
            for _ in range(10):
                ii = random.randrange(size)
                jj = random.randrange(size)
                cur_mat[ii, jj] = -cur_mat[ii, jj]
            cur_log = logabs_det(cur_mat)

    # Return the best matrix discovered (as plain Python ints)
    return best_mat.astype(int)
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
